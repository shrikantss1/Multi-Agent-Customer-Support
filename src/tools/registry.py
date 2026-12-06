"""The one list of tools the agents may use, and how to bind them to a model.

Tool names are checked in three places, so a made-up name cannot run:
1. `bind_tools` sends every tool with `strict=True`, so the provider limits
   the model to these tool names and argument schemas while it generates.
2. `check_tool_names` rejects any tool call whose name is not in the list.
   This covers servers that ignore `strict` (see OPENAI_BASE_URL).
3. LangGraph's ToolNode answers an unknown name with an error message, so the
   model can correct itself.
"""

import re
from collections.abc import Iterable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from src.tools.catalog import (
    browse_songs_by_genre,
    get_track_details,
    search_albums_by_artist,
    search_songs_by_title,
    search_tracks_by_artist,
)
from src.tools.invoices import (
    get_customer_invoices,
    get_invoice_line_items,
    get_invoice_support_rep,
    get_purchased_tracks,
)

# What the OpenAI API accepts as a function name.
VALID_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")

CATALOG_TOOLS: tuple[BaseTool, ...] = (
    search_albums_by_artist,
    search_songs_by_title,
    search_tracks_by_artist,
    browse_songs_by_genre,
    get_track_details,
)
INVOICE_TOOLS: tuple[BaseTool, ...] = (
    get_customer_invoices,
    get_purchased_tracks,
    get_invoice_support_rep,
    get_invoice_line_items,
)
ALL_TOOLS: tuple[BaseTool, ...] = CATALOG_TOOLS + INVOICE_TOOLS


def tool_names(tools: Iterable[BaseTool]) -> frozenset[str]:
    """Return the names of `tools`. Raises ValueError for a bad or repeated name."""
    names: list[str] = []
    for tool in tools:
        if not VALID_TOOL_NAME.fullmatch(tool.name):
            raise ValueError(f"Invalid tool name: {tool.name!r}")
        names.append(tool.name)
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate tool names: {sorted(names)}")
    return frozenset(names)


def bind_tools(model: BaseChatModel, tools: Sequence[BaseTool]):
    """Bind `tools` to `model` with constrained decoding switched on.

    Give each agent only its own tools, so the allowed names stay few.
    """
    tool_names(tools)  # fail early on a bad or repeated name
    return model.bind_tools(tools, strict=True, parallel_tool_calls=False)


def check_tool_names(message: AIMessage, tools: Sequence[BaseTool]) -> list[str]:
    """Return the names in the model's tool calls that are not in `tools`."""
    allowed = tool_names(tools)
    return [call["name"] for call in message.tool_calls if call["name"] not in allowed]
