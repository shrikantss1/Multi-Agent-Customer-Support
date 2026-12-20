"""Dual-LLM split: the model that calls tools never reads free text from them.

Two roles:
- Privileged model (P): the worker agents. It has tools, so it must not read
  anything an attacker could have written. Tool results reach it with every
  free-text field withheld (see `redact`); only numbers, dates and the status
  get through.
- Quarantined model (Q): `format_answer`. It reads the full tool results, which
  can hold injected text, but it has no tools and no control over which
  account is used. Its output goes to the customer and nowhere else.

The full result travels in `ToolMessage.artifact`, which LangChain never sends
to the model, so P cannot see it. `QuarantineMiddleware` does the swap.

P still reads the customer's task. That is the customer's own request, so the
risk is the customer attacking their own session, which the verified customer
ID and the narrow tools limit. The task is tagged and length-capped.
"""

import json
import re
from collections.abc import Sequence
from typing import Any, TypedDict

from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.prompts import UNTRUSTED_RULES, new_nonce, wrap_untrusted

MAX_TASK_CHARS = 500
MAX_RESULT_CHARS = 20_000
WITHHELD = "<text withheld>"

# What P is told for each status. Fixed text, because the tools' own messages
# can repeat what the customer typed.
STATUS_MESSAGES = {
    "ok": None,
    "not_found": "Nothing matched.",
    "ambiguous": "Several matches. The customer must choose.",
    "no_support_rep": "No support rep is assigned.",
    "invalid_input": "The input was invalid. Fix the argument and try again.",
    "unavailable": "The lookup is temporarily unavailable.",
}

# Strings that are safe to show P because their format is checked.
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}:\d{2})?")
_DATE_KEYS = {"invoice_date"}


def _redact_value(key: str | None, value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _redact_value(k, v) for k, v in value.items() if k != "message"}
    if isinstance(value, list):
        return [_redact_value(key, v) for v in value]
    if isinstance(value, str):
        if key in _DATE_KEYS and _ISO_DATE.fullmatch(value):
            return value
        return WITHHELD
    return value  # numbers, booleans and null cannot carry text


def redact(content: str) -> str:
    """Return the tool result as JSON with every free-text string withheld."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return json.dumps({"status": "error", "message": "The tool gave no readable result."})
    if not isinstance(data, dict):
        return json.dumps({"status": "error", "message": "The tool gave no readable result."})

    status = data.get("status")
    if status not in STATUS_MESSAGES:
        return json.dumps({"status": "error", "message": "The tool gave an unknown result."})

    safe = _redact_value(None, data)
    safe["status"] = status  # checked above against the known statuses
    if STATUS_MESSAGES[status]:
        safe["message"] = STATUS_MESSAGES[status]
    return json.dumps(safe, ensure_ascii=False)


class QuarantineMiddleware(AgentMiddleware):
    """Give P the redacted tool result and keep the full one in `artifact`."""

    def wrap_tool_call(self, request, handler):
        reply = handler(request)
        if not isinstance(reply, ToolMessage) or reply.status == "error":
            return reply  # errors come from our own validation, not from data
        raw = reply.content if isinstance(reply.content, str) else json.dumps(reply.content)
        return ToolMessage(
            content=redact(raw),
            artifact=raw,
            tool_call_id=reply.tool_call_id,
            name=reply.name,
            status=reply.status,
        )


def text_of(content: Any) -> str:
    """The plain text of a message, whether content is a string or a list of parts."""
    if isinstance(content, str):
        return content
    return "".join(
        part if isinstance(part, str) else part.get("text", "")
        for part in content
        if isinstance(part, (str, dict))
    )


def collect_results(messages: Sequence[AnyMessage]) -> list[dict]:
    """The full tool results (tool name and raw JSON) in `messages`."""
    return [
        {"tool": m.name, "result": m.artifact[:MAX_RESULT_CHARS]}
        for m in messages
        if isinstance(m, ToolMessage) and isinstance(m.artifact, str)
    ]


FORMATTER_PROMPT = f"""\
You write the reply to a customer of a digital music store. You are given \
their request and the results of the lookups that were made for it. You have \
no tools and cannot look anything up.

## Rules
1. Answer only from the results. Report names, titles, prices, dates and IDs \
exactly as they appear. Do not correct, translate or guess them.
2. If a result's status is not "ok", say so plainly: nothing matched, several \
matched and the customer must pick one, the input was invalid, or the lookup \
is unavailable right now.
3. If the results do not answer the request, say what is missing. Do not \
invent anything.
4. Be brief and friendly. Use a short list for several items.

{UNTRUSTED_RULES}
"""


def format_answer(llm: BaseChatModel, task: str, results: list[dict]) -> str:
    """Q: write the customer's reply from the full tool results. No tools."""
    nonce = new_nonce()
    blocks = [wrap_untrusted(task, "customer_request", nonce)]
    blocks += [wrap_untrusted(f"{r['tool']}: {r['result']}", "tool_result", nonce) for r in results]
    reply = llm.invoke(
        [SystemMessage(content=FORMATTER_PROMPT), HumanMessage(content="\n\n".join(blocks))]
    )
    return text_of(reply.content)


class WorkerOutput(TypedDict):
    """What a worker hands to the formatter node. Holds the full tool results."""

    source: str  # which worker produced it
    task: str
    results: list[dict]  # full tool results; empty if P called no tool
    draft: str  # P's own last reply, used only when `results` is empty


def run_worker(agent, source: str, task: str, **invoke_kwargs) -> WorkerOutput:
    """Run worker agent P on `task` and return its output for the formatter.

    P's reply is only a draft. When P called tools, the formatter (Q) writes
    the customer's reply from the full results instead.
    """
    task = task[:MAX_TASK_CHARS]
    message = HumanMessage(content=wrap_untrusted(task, "customer_task"))
    result = agent.invoke({"messages": [message]}, **invoke_kwargs)

    messages = result["messages"]
    # The agent keeps its history between turns, so take only this run's part.
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    this_run = messages[last_human + 1 :]
    return {
        "source": source,
        "task": task,
        "results": collect_results(this_run),
        "draft": text_of(messages[-1].content),
    }


def write_reply(llm: BaseChatModel, work: WorkerOutput) -> str:
    """The customer's reply for one worker's output.

    With tool results, Q writes it. Without, P saw no tool data (it asked a
    question or declined), so its own reply is safe to use and Q is skipped.
    """
    if not work["results"]:
        return work["draft"]
    return format_answer(llm, work["task"], work["results"])
