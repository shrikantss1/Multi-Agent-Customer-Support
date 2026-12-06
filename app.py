"""Tool tester: a small Gradio UI to call the agent tools by hand.

Run with `python app.py`. It needs no API key because no LLM is involved yet.
"""

import json
import sys

import gradio as gr
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from src.config import DEFAULT_PORT
from src.db.database import verify_database
from src.tools.context import CustomerContext
from src.tools.registry import ALL_TOOLS

TOOLS = {t.name: t for t in ALL_TOOLS}
# The tools that read the signed-in customer's ID from the context.
CUSTOMER_TOOLS = {name for name, t in TOOLS.items() if "runtime" in t.get_input_schema().model_fields}


def _template(name: str) -> str:
    """A JSON object with an empty value for each of the tool's arguments."""
    return json.dumps({arg: "" for arg in TOOLS[name].args}, indent=2)


def describe(name: str) -> tuple[str, str]:
    """Return the tool's description and a blank arguments template."""
    return TOOLS[name].description, _template(name)


def _invoke_as_customer(tool, args: dict, customer_id: float | None) -> str:
    """Run a tool that needs the signed-in customer, through a one-node graph."""
    context = CustomerContext(int(customer_id or 0))
    graph = StateGraph(MessagesState, context_schema=CustomerContext)
    graph.add_node("tools", ToolNode([tool]))
    graph.add_edge(START, "tools")
    call = {"name": tool.name, "args": args, "id": "tester"}
    reply = graph.compile().invoke(
        {"messages": [AIMessage(content="", tool_calls=[call])]}, context=context
    )
    return reply["messages"][-1].content


def run_tool(name: str, raw_args: str, customer_id: float | None) -> str:
    """Call the tool with the JSON arguments and pretty-print its JSON reply.

    `customer_id` plays the signed-in customer. The model never sets it.
    """
    try:
        args = json.loads(raw_args)
        if not isinstance(args, dict):
            raise ValueError("Arguments must be a JSON object")
    except ValueError as exc:
        return f"Bad arguments: {exc}"

    try:
        if name in CUSTOMER_TOOLS:
            result = _invoke_as_customer(TOOLS[name], args, customer_id)
        else:
            result = TOOLS[name].invoke(args)
    except Exception as exc:  # show any failure in the UI instead of crashing
        return f"{type(exc).__name__}: {exc}"

    try:
        return json.dumps(json.loads(result), indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(result)


def build_ui() -> gr.Blocks:
    first = next(iter(TOOLS))
    description, template = describe(first)

    with gr.Blocks(title="Tool tester") as demo:
        gr.Markdown("# Music store tool tester\nPick a tool, fill in its arguments, run it.")
        tool_name = gr.Dropdown(list(TOOLS), value=first, label="Tool")
        tool_description = gr.Textbox(description, label="Description", interactive=False, lines=4)
        customer = gr.Number(
            5, precision=0, minimum=1, label="Signed-in customer ID (invoice tools only)"
        )
        args = gr.Code(template, language="json", label="Arguments (JSON)")
        run = gr.Button("Run", variant="primary")
        output = gr.Code(label="Result", language="json", interactive=False)

        tool_name.change(describe, tool_name, [tool_description, args])
        run.click(run_tool, [tool_name, args, customer], output)
    return demo


def main() -> int:
    health = verify_database()
    if not health.ok:
        print(f"Database check failed: {health.error}", file=sys.stderr)
        return 1
    print(f"Database OK ({health.table_count} tables)")

    build_ui().launch(server_port=DEFAULT_PORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
