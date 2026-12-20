


from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from src.agents.formatter import formatter_node
from src.agents.memory import load_memory_node, make_create_memory_node
from src.agents.music_catalog import music_catalog_node
from src.agents.orchistrator import orchistrator_node
from src.agents.invoice import invoice_node
from src.agents.state import MusicStoreState
from src.agents.synthesizer import synthesizer_node
from src.config import llm
from src.verification import build_extractor, make_verify_node

def build_music_agent(
    store: BaseStore | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Return a graph that answers questions about the music catalog.

    `store` keeps each verified customer's saved preferences across
    conversations and `checkpointer` snapshots each conversation thread. Both
    default to in-memory versions, which are lost when the program stops. Pass
    Postgres-backed ones (see src/persistence.py) to keep them for good.
    """
    graph = StateGraph(MusicStoreState)
    # Looks for an email, phone number or customer ID in the message and, if it
    # finds exactly one customer, puts customer_id in the state. It does nothing
    # once a customer is verified, and a failed lookup does not stop the run.
    graph.add_node("verification", make_verify_node(build_extractor(llm)))
    # Reads the verified customer's saved preferences into the state.
    graph.add_node("load_memory", load_memory_node)
    graph.add_node("orchestrator", orchistrator_node)
    graph.add_node("music_catalog", music_catalog_node)
    graph.add_node("invoice", invoice_node)
    # Q: the quarantined LLM. It reads the workers' full tool results.
    graph.add_node("formatter", formatter_node)
    graph.add_node("synthesizer", synthesizer_node)
    # Saves any preferences the customer just stated, after the reply is ready.
    graph.add_node("create_memory", make_create_memory_node(llm))
    graph.add_edge(START, "verification")
    graph.add_edge("verification", "load_memory")
    graph.add_edge("load_memory", "orchestrator")

    graph.add_edge("synthesizer", "create_memory")
    graph.add_edge("create_memory", END)
    compiled = graph.compile(checkpointer=checkpointer or InMemorySaver(), store=store or InMemoryStore())
    return compiled



