"""Facts about the signed-in user that tools need but the model must never set."""

from dataclasses import dataclass

from langchain.tools import ToolRuntime


@dataclass(frozen=True)
class CustomerContext:
    """Who is asking. Built from the authenticated session, never from model output.

    Pass it when running the agent: `agent.invoke(..., context=CustomerContext(5))`.
    """

    customer_id: int

    def __post_init__(self) -> None:
        # bool is an int subclass, so reject it explicitly.
        if (
            not isinstance(self.customer_id, int)
            or isinstance(self.customer_id, bool)
            or self.customer_id <= 0
        ):
            raise ValueError(
                f"customer_id must be a positive whole number: {self.customer_id!r}"
            )


def current_customer_id(runtime: ToolRuntime[CustomerContext]) -> int:
    """Return the signed-in customer's ID.

    Raises RuntimeError if the agent was run without a CustomerContext. That is
    a bug in the caller, so it fails loudly instead of guessing a customer.
    """
    context = runtime.context
    if not isinstance(context, CustomerContext):
        raise RuntimeError(
            "No CustomerContext: run the agent with context=CustomerContext(customer_id)"
        )
    return context.customer_id
