"""Tests for long-term memory: the profile schema, extraction and the memory nodes."""

import pytest
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from src.agents.memory import load_memory_node, make_create_memory_node
from src.memory import (
    MAX_PREFERENCES,
    MEMORY_EXTRACTION_PROMPT,
    MEMORY_WINDOW,
    UserProfile,
    extract_profile,
    load_profile,
    preferences_prompt_section,
    save_profile,
)


def profile(*items: str) -> UserProfile:
    return UserProfile(music_preferences=list(items))


class FakeExtractorLLM:
    """Stands in for a chat model: `with_structured_output` returns a canned UserProfile."""

    def __init__(self, result: UserProfile | Exception):
        self.result = result
        self.calls: list[list] = []

    def with_structured_output(self, schema, **kwargs):
        assert schema is UserProfile
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


# --- schema ---------------------------------------------------------------


def test_profile_is_cleaned():
    result = profile("  rock ", "Rock", "AC/DC.", "", "   ", "<b>jazz</b>", "a" * 61, "hip   hop")
    assert result.music_preferences == ["rock", "AC/DC", "bjazz/b", "hip hop"]


def test_profile_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        UserProfile(music_preferences=[], favorite_color="red")


def test_prompt_string():
    assert profile("rock", "AC/DC", "jazz").to_prompt_string() == "Music Preferences: rock, AC/DC, jazz"
    assert profile().to_prompt_string() == ""


# --- merge ----------------------------------------------------------------


def test_merge_is_a_union_that_keeps_existing_items_and_order():
    merged = profile("rock", "AC/DC").merge(profile("jazz", "ROCK", "ac/dc", "blues"))
    assert merged.music_preferences == ["rock", "AC/DC", "jazz", "blues"]


def test_merge_with_nothing_new_changes_nothing():
    saved = profile("rock", "AC/DC")
    assert saved.merge(profile()) == saved
    assert saved.merge(profile("Rock")) == saved


def test_merge_never_removes_or_overwrites():
    saved = profile("Rock", "jazz")
    merged = saved.merge(profile("pop"))
    assert set(saved.music_preferences) <= set(merged.music_preferences)
    assert merged.music_preferences[0] == "Rock"  # spelling already saved is kept


def test_merge_does_not_change_its_inputs():
    saved, new = profile("rock"), profile("jazz")
    saved.merge(new)
    assert saved.music_preferences == ["rock"] and new.music_preferences == ["jazz"]


def test_a_full_profile_keeps_what_it_has():
    full = profile(*[f"band {i}" for i in range(MAX_PREFERENCES)])
    assert full.merge(profile("jazz")) == full
    almost = profile(*[f"band {i}" for i in range(MAX_PREFERENCES - 1)])
    assert len(almost.merge(profile("jazz", "blues")).music_preferences) == MAX_PREFERENCES


# --- store ----------------------------------------------------------------


def test_profiles_are_stored_per_customer():
    store = InMemoryStore()
    assert load_profile(store, 1) == profile()
    save_profile(store, 1, profile("rock"))
    assert load_profile(store, 1) == profile("rock")
    assert load_profile(store, 2) == profile()


# --- extraction -----------------------------------------------------------


def test_extraction_reads_the_customer_and_marks_the_assistant_as_context():
    llm = FakeExtractorLLM(profile("rock"))
    messages = [
        AIMessage(content="Do you like blues?"),
        HumanMessage(content="Yes. I love rock"),
        ToolMessage(content="SECRET TOOL TEXT", tool_call_id="1"),
    ]
    assert extract_profile(llm, messages) == profile("rock")
    system, human = llm.calls[0]
    text = human.content
    assert "CUSTOMER: Yes. I love rock" in text
    assert "ASSISTANT (context only): Do you like blues?" in text
    assert "SECRET TOOL TEXT" not in text
    assert "<untrusted-" in text


def test_extraction_reads_only_the_last_messages():
    llm = FakeExtractorLLM(profile())
    messages = [HumanMessage(content=f"message {i}") for i in range(MEMORY_WINDOW + 5)]
    extract_profile(llm, messages)
    text = llm.calls[0][1].content
    assert "message 4" not in text and "message 5" in text


def test_extraction_skips_the_model_without_a_customer_message():
    llm = FakeExtractorLLM(profile("rock"))
    assert extract_profile(llm, []) == profile()
    assert extract_profile(llm, [AIMessage(content="Hello!")]) == profile()
    assert llm.calls == []


def test_prompt_separates_statements_from_questions():
    assert '"I love rock"' in MEMORY_EXTRACTION_PROMPT
    assert '"Do you have rock?"' in MEMORY_EXTRACTION_PROMPT
    assert "empty list" in MEMORY_EXTRACTION_PROMPT


# --- nodes ----------------------------------------------------------------


def test_load_memory_builds_the_preference_string():
    store = InMemoryStore()
    save_profile(store, 5, profile("rock", "AC/DC", "jazz"))
    update = load_memory_node({"customer_id": 5, "messages": []}, store)
    assert update == {"user_preferences": "Music Preferences: rock, AC/DC, jazz"}


@pytest.mark.parametrize("state", [{"messages": []}, {"customer_id": None, "messages": []}])
def test_load_memory_is_empty_without_a_verified_customer(state):
    store = InMemoryStore()
    save_profile(store, 5, profile("rock"))
    assert load_memory_node(state, store) == {"user_preferences": ""}


def test_load_memory_is_empty_for_a_new_customer():
    assert load_memory_node({"customer_id": 9, "messages": []}, InMemoryStore()) == {
        "user_preferences": ""
    }


def test_load_memory_survives_a_broken_store():
    class Broken(InMemoryStore):
        def get(self, *args, **kwargs):
            raise RuntimeError("down")

    assert load_memory_node({"customer_id": 5, "messages": []}, Broken()) == {"user_preferences": ""}


def state_with(text: str, customer_id=5) -> dict:
    return {"customer_id": customer_id, "messages": [HumanMessage(content=text)]}


def test_create_memory_adds_new_preferences_to_existing_ones():
    store = InMemoryStore()
    save_profile(store, 5, profile("jazz"))
    node = make_create_memory_node(FakeExtractorLLM(profile("rock", "Jazz")))
    update = node(state_with("I love rock"), store)
    assert load_profile(store, 5) == profile("jazz", "rock")
    assert update == {"user_preferences": "Music Preferences: jazz, rock"}


def test_create_memory_saves_nothing_when_nothing_is_stated():
    store = InMemoryStore()
    save_profile(store, 5, profile("jazz", "AC/DC"))
    node = make_create_memory_node(FakeExtractorLLM(profile()))
    assert node(state_with("Do you have rock?"), store) == {}
    assert load_profile(store, 5) == profile("jazz", "AC/DC")


def test_create_memory_does_not_create_a_profile_when_nothing_is_stated():
    store = InMemoryStore()
    make_create_memory_node(FakeExtractorLLM(profile()))(state_with("hello"), store)
    assert store.get(("user_profiles",), "5") is None


def test_create_memory_needs_a_verified_customer():
    store = InMemoryStore()
    llm = FakeExtractorLLM(profile("rock"))
    node = make_create_memory_node(llm)
    assert node(state_with("I love rock", customer_id=None), store) == {}
    assert llm.calls == [] and store.search(("user_profiles",)) == []


def test_create_memory_keeps_the_old_profile_when_extraction_fails():
    store = InMemoryStore()
    save_profile(store, 5, profile("jazz"))
    node = make_create_memory_node(FakeExtractorLLM(RuntimeError("model down")))
    assert node(state_with("I love rock"), store) == {}
    assert load_profile(store, 5) == profile("jazz")


# --- reaching the music agent ----------------------------------------------


class RecordingModel(BaseChatModel):
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "recording"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Done."))])


def system_prompt_sent(context) -> str:
    from src.agents.music_catalog import MusicContext, personalize

    model = RecordingModel(seen=[])
    agent = create_agent(
        model=model,
        tools=[],
        system_prompt="BASE PROMPT",
        middleware=[personalize],
        context_schema=MusicContext,
    )
    agent.invoke({"messages": [HumanMessage(content="recommend something")]}, context=context)
    return model.seen[0][0].content


def test_music_agent_prompt_carries_the_preferences():
    from src.agents.music_catalog import MusicContext

    prompt = system_prompt_sent(MusicContext(preferences="Music Preferences: rock, AC/DC"))
    assert prompt.startswith("BASE PROMPT")
    assert "Music Preferences: rock, AC/DC" in prompt
    assert "<untrusted-" in prompt


def test_music_agent_prompt_is_unchanged_without_preferences():
    from src.agents.music_catalog import MusicContext

    assert system_prompt_sent(MusicContext(preferences="")) == "BASE PROMPT"
    assert system_prompt_sent(None) == "BASE PROMPT"
    assert preferences_prompt_section("") == ""
