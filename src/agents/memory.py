"""Memory nodes: load a customer's saved preferences, and save new ones.

Both nodes work only for a verified customer, because the profile is keyed by
`customer_id`, which only the verification node sets. For an unverified
customer they do nothing. Neither node may break a reply: a store or model
failure is logged and the run goes on without memory.
"""

import logging

from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore

from src.agents.state import MusicStoreState
from src.memory import extract_profile, load_profile, save_profile

logger = logging.getLogger(__name__)


def load_memory_node(state: MusicStoreState, store: BaseStore) -> dict:
    """Put the customer's saved preferences into the state as one string.

    The string looks like "Music Preferences: rock, AC/DC, jazz", and is empty
    when the customer is not verified or has none saved. It is replaced on every
    turn, so it never carries over from a customer who is no longer verified.
    """
    customer_id = state.get("customer_id")
    if customer_id is None:
        return {"user_preferences": ""}
    try:
        profile = load_profile(store, customer_id)
    except Exception:
        logger.exception("Could not load the profile of customer %s", customer_id)
        return {"user_preferences": ""}
    return {"user_preferences": profile.to_prompt_string()}


def make_create_memory_node(llm: BaseChatModel):
    """Build the node that saves new preferences after a reply.

    It reads the last few messages, asks `llm` which preferences the customer
    stated, and merges them into the saved profile with a set union. Existing
    preferences are never removed or overwritten, and when nothing new is found
    nothing is written.
    """

    def create_memory(state: MusicStoreState, store: BaseStore) -> dict:
        customer_id = state.get("customer_id")
        if customer_id is None:
            return {}
        try:
            found = extract_profile(llm, state.get("messages", []))
            saved = load_profile(store, customer_id)
            merged = saved.merge(found)
            if merged == saved:
                return {}
            save_profile(store, customer_id, merged)
        except Exception:
            logger.exception("Could not update the profile of customer %s", customer_id)
            return {}
        return {"user_preferences": merged.to_prompt_string()}

    return create_memory
