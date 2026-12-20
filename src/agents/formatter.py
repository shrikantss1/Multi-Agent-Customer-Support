"""The quarantined LLM (Q) as its own graph node.

It receives a worker's full tool results, which can hold injected text, and
writes the customer's reply. It has no tools and nothing here lets it pick a
customer or call anything, so injected text can at worst change the wording
of the reply. See src/quarantine.py.
"""

from langgraph.types import Command

from src.config import llm
from src.quarantine import WorkerOutput, write_reply


def formatter_node(work: WorkerOutput) -> Command:
    """Turn one worker's output into a reply, then hand it to the synthesizer."""
    answer = write_reply(llm, work)
    return Command(
        update={"agent_results": [{"source": work["source"], "response": answer}]},
        goto="synthesizer",
    )
