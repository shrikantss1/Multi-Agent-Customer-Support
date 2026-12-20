


from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from src.agents.formatter import formatter_node
from src.agents.music_catalog import music_catalog_node
from src.agents.orchistrator import orchistrator_node
from src.agents.invoice import invoice_node
from src.agents.state import MusicStoreState
from src.agents.synthesizer import synthesizer_node
from src.config import llm
from src.verification import build_extractor, make_verify_node

def build_music_agent():
    """Return a graph that answers questions about the music catalog."""    
    graph = StateGraph(MusicStoreState)
    # Looks for an email, phone number or customer ID in the message and, if it
    # finds exactly one customer, puts customer_id in the state. It does nothing
    # once a customer is verified, and a failed lookup does not stop the run.
    graph.add_node("verification", make_verify_node(build_extractor(llm)))
    graph.add_node("orchestrator", orchistrator_node)
    graph.add_node("music_catalog", music_catalog_node)
    graph.add_node("invoice", invoice_node)
    # Q: the quarantined LLM. It reads the workers' full tool results.
    graph.add_node("formatter", formatter_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_edge(START, "verification")
    graph.add_edge("verification", "orchestrator")

    graph.add_edge("synthesizer", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    return compiled



