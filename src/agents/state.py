

from typing import Annotated, Literal, NotRequired, TypedDict

from langchain.messages import AnyMessage
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field, field_validator

VerificationStatus = Literal[
    "verified",  # exactly one customer matched
    "not_found",  # the identifier matches no customer
    "ambiguous",  # it matches several customers, so none can be trusted
    "no_identifier",  # the message has none, or has more than one
    "invalid",  # the model's answer was not a well-formed identifier
]

Route = Literal["music_catalog", "invoice"]


class VerificationState(MessagesState, total=False):
    """Graph state. `customer_id` is set only by this node, never by the model.

    Both fields are optional: they are absent until verification runs, and
    flows that need no account (such as browsing the catalog) never set them.
    """

    customer_id: int | None
    verification_status: VerificationStatus


def agent_results_reducer(current: list[dict], update: list[dict]) -> list[dict]:
    if not update:
        return []
    return current + update


class AgentTask(BaseModel):
    """One piece of work for one agent: which agent, what to do, and what to ask."""

    task: Route = Field(description="The agent that should do this task.")
    task_description: str = Field(
        description="Short note on what this agent must find out or do for the customer."
    )
    user_query: str = Field(
        description=(
            "Self-contained question for this agent, in the customer's own "
            "words and details. It covers only this agent's part of the request."
        )
    )


class MusicStoreState(VerificationState):
    """Top Level state that flows throughout the graph.

    Inherits `messages`, `customer_id` and `verification_status` from
    VerificationState, so the verification node and the rest of the graph
    share one definition of who the customer is.
    """

    user_query: str
    # Set by the orchestrator; absent until it has run.
    tasks: NotRequired[list[dict]]
    requires_synthesis: bool
    # Set by load_memory: the customer's saved preferences as one string, such
    # as "Music Preferences: rock, AC/DC". Empty if none or not verified.
    user_preferences: NotRequired[str]
    agent_results: Annotated[list[dict], agent_results_reducer]
    final_answer: str | None


class ClassificationResult(BaseModel):
    """The orchestrator's answer: the tasks to run, one per agent."""

    tasks: list[AgentTask] = Field(
        description=(
            "One task for each agent that should handle the customer's message: "
            "one task, or two when it needs both the catalog and the customer's invoices."
        )
    )

    @field_validator("tasks")
    @classmethod
    def _tasks_valid(cls, value: list[AgentTask]) -> list[AgentTask]:
        if not value:
            raise ValueError("tasks must contain at least one task")
        # One task per agent: keep the first for each, in the order given.
        first: dict[str, AgentTask] = {}
        for item in value:
            first.setdefault(item.task, item)
        return list(first.values())


class WorkerInput(TypedDict):
    """Input handed to a sub-agent (catalog or invoice) by the orchestrator."""

    messages: list[AnyMessage]
    user_query: str
    # The verified customer, copied from MusicStoreState. Absent if not verified.
    customer_id: NotRequired[int | None]
    # The customer's saved preferences as one string. Absent or empty if none.
    user_preferences: NotRequired[str]
