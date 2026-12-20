


from langchain.messages import AIMessage

from src.agents.state import MusicStoreState
from src.config import llm


def _reply(answer: str) -> dict:
    """The final answer, also added to the conversation so later nodes and turns see it."""
    return {"final_answer": answer, "messages": [AIMessage(content=answer)]}


def synthesizer_node(state: MusicStoreState):
    """Merge results from one or more agents into a single user-facing reply."""
    results = state.get("agent_results", [])
    user_query = state.get("user_query", "")

    if not results:
        return _reply("Sorry, I couldn't process that request. Please try again.")

    if len(results) == 1:
        return _reply(results[0]["response"])

    parts = "\n\n".join(
        f"[{r['source'].upper()}]:\n{r['response']}" for r in results
    )

    prompt = (
        f"You are combining responses from multiple specialist agents.\n\n"
        f"CUSTOMER QUERY: {user_query}\n\n"
        f"AGENT RESPONSES:\n{parts}\n\n"
        "Write a single, coherent reply that addresses every part of the "
        "customer's query. Be concise."
    )

    merged = llm.invoke(prompt)
    return _reply(merged.text)
