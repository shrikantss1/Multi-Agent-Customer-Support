"""Timeout, retry with exponential backoff and a circuit breaker for tool calls.

The tools share one dependency, the database, so they share one breaker. If
each tool had its own, every tool would have to fail on its own before the
others learned the database was down.

How a call goes:
1. The breaker is asked first. If it is open, the call fails at once.
2. The call runs with a timeout.
3. A transient failure (see `is_transient`) is retried after a growing, random
   pause, as long as the breaker stays closed. Other errors, such as a bug or
   bad input, are raised straight away and are never retried.
4. When the retries run out, or the breaker opens, the call raises a
   ToolUnavailableError. `handle_unavailable` turns that into a JSON reply the
   model can read, so a database outage does not crash the agent.

A timed-out call cannot be killed (Python threads cannot be stopped), so it may
finish in the background. Only use this for read-only calls, as the tools are.
"""

import functools
import json
import logging
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

from sqlalchemy.exc import DBAPIError, TimeoutError as PoolTimeout

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


class ToolUnavailableError(Exception):
    """The dependency could not be used. Safe to show to the model."""


class CircuitOpenError(ToolUnavailableError):
    """The breaker is open, so the call was not tried."""


class CallTimeoutError(ToolUnavailableError):
    """The call took longer than its timeout, on every attempt."""


class RetriesExhaustedError(ToolUnavailableError):
    """A transient error kept happening until the attempts ran out."""


@dataclass(frozen=True)
class RetryPolicy:
    """Limits for one call. Delays are in seconds."""

    timeout: float = 5.0  # for each attempt, not for all of them
    max_attempts: int = 3  # the first try counts
    base_delay: float = 0.2
    max_delay: float = 2.0

    def __post_init__(self) -> None:
        if self.timeout <= 0 or self.max_attempts < 1:
            raise ValueError("timeout must be above 0 and max_attempts at least 1")
        if self.base_delay < 0 or self.max_delay < self.base_delay:
            raise ValueError("need 0 <= base_delay <= max_delay")

    def delay(self, attempt: int, rng: Callable[[], float] = random.random) -> float:
        """Pause after the failed `attempt` (1 is the first): 0.2, 0.4, 0.8 ...

        Half is fixed and half is random, so clients that failed together do
        not all retry at the same moment.
        """
        ceiling = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return ceiling / 2 + rng() * ceiling / 2


class CircuitBreaker:
    """Stops calling a dependency that keeps failing, then probes it again.

    closed    calls go through. `failure_threshold` failures in a row open it.
    open      calls fail at once, for `recovery_timeout` seconds.
    half-open after that, one probe call is let through. If it works the
              breaker closes. If it fails the breaker opens again.
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1 or recovery_timeout <= 0:
            raise ValueError("failure_threshold must be >= 1 and recovery_timeout > 0")
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._probing = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if self._clock() - self._opened_at >= self.recovery_timeout:
                return "half-open"
            return "open"

    def before_call(self) -> None:
        """Raise CircuitOpenError unless a call may go ahead."""
        with self._lock:
            if self._opened_at is None:
                return
            if self._clock() - self._opened_at < self.recovery_timeout:
                raise CircuitOpenError(f"{self.name} is unavailable (circuit open)")
            if self._probing:  # someone else is already testing it
                raise CircuitOpenError(f"{self.name} is unavailable (circuit probing)")
            self._probing = True

    def record_success(self) -> None:
        with self._lock:
            if self._opened_at is not None:
                logger.info("Circuit %s closed", self.name)
            self._failures = 0
            self._opened_at = None
            self._probing = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._probing or self._failures >= self.failure_threshold:
                if self._opened_at is None or self._probing:
                    logger.warning("Circuit %s opened", self.name)
                self._opened_at = self._clock()
                self._probing = False

    def reset(self) -> None:
        self.record_success()


_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tool-call")
_breakers: dict[str, CircuitBreaker] = {}
_breakers_lock = threading.Lock()


def get_breaker(name: str) -> CircuitBreaker:
    """Return the shared breaker for a dependency, creating it on first use."""
    with _breakers_lock:
        if name not in _breakers:
            _breakers[name] = CircuitBreaker(name)
        return _breakers[name]


def is_transient(exc: BaseException) -> bool:
    """True for errors that may go away by themselves: a busy or locked
    database, a lost connection or an empty connection pool."""
    if isinstance(exc, (PoolTimeout, sqlite3.OperationalError)):
        return True
    return isinstance(exc, DBAPIError) and (
        exc.connection_invalidated or isinstance(exc.orig, sqlite3.OperationalError)
    )


def call_resilient(
    fn: Callable[P, R],
    *args: P.args,
    breaker: CircuitBreaker,
    policy: RetryPolicy = RetryPolicy(),
    sleep: Callable[[float], None] | None = None,
    rng: Callable[[], float] = random.random,
    **kwargs: P.kwargs,
) -> R:
    """Call `fn` with a timeout, retries and the breaker. See the module doc."""
    sleep = sleep or time.sleep
    last: BaseException | None = None
    for attempt in range(1, policy.max_attempts + 1):
        breaker.before_call()  # raises CircuitOpenError, which ends the retries
        future = _executor.submit(fn, *args, **kwargs)
        try:
            result = future.result(timeout=policy.timeout)
        except FutureTimeout:
            future.cancel()
            last = CallTimeoutError(
                f"{breaker.name} did not answer within {policy.timeout:g}s"
            )
        except Exception as exc:
            if not is_transient(exc):
                breaker.record_success()  # it answered, so it is up
                raise
            last = exc
        else:
            breaker.record_success()
            return result

        breaker.record_failure()
        logger.warning(
            "%s attempt %d/%d failed: %r", breaker.name, attempt, policy.max_attempts, last
        )
        if attempt < policy.max_attempts:
            sleep(policy.delay(attempt, rng))

    if isinstance(last, CallTimeoutError):
        raise last
    raise RetriesExhaustedError(
        f"{breaker.name} failed after {policy.max_attempts} attempts"
    ) from last


def resilient(
    dependency: str, policy: RetryPolicy = RetryPolicy()
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator: run the function through `call_resilient` for `dependency`."""

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            return call_resilient(
                fn, *args, breaker=get_breaker(dependency), policy=policy, **kwargs
            )

        return wrapper

    return decorate


def unavailable_response(message: str) -> str:
    return json.dumps({"status": "unavailable", "message": message})


def handle_unavailable(fn: Callable[P, str]) -> Callable[P, str]:
    """Decorator for a tool: answer with an "unavailable" reply, not a crash.

    Put it under `@tool`, so the tool keeps its name, docstring and arguments.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except ToolUnavailableError as exc:
            return unavailable_response(
                f"{exc}. This is temporary. Tell the customer the lookup is not "
                "available right now and to try again shortly. Do not retry it yourself."
            )

    return wrapper
