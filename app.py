"""Chat UI for the music catalog agent.

Run with `python app.py -cli` (terminal) or `python app.py -ui` (Gradio). The UI only sends messages to the agent built in
src/agents/graph.py. It never calls a tool itself. It needs an API key in .env.
"""

import argparse
import logging
import sys

import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from langchain_openai import ChatOpenAI
from langsmith import uuid7

from src.agents.graph import build_music_agent
from src.config import load_settings
from src.db.database import verify_database
from src.persistence import Persistence, open_persistence
from src.config import llm
import uuid

logger = logging.getLogger(__name__)

CLI_SESSION = "cli"
NEED_VERIFY_MESSAGE = (
    "Tell the assistant your email, phone number or customer ID in the chat. "
    "Once you are verified, your previous conversations appear here."
)


class DigitalMusicAssistant:
    """Chat assistant for the digital music store, with a Gradio UI and a terminal loop."""

    def __init__(self, settings, persistence: Persistence, channel: str = "cli"):
        self.threads: dict[str, str] = {}
        # Threads whose run is paused, waiting for the user to answer a question.
        self.waiting: set[str] = set()

        self.agent = build_music_agent(
            store=persistence.store, checkpointer=persistence.checkpointer
        )
        self.thread_id = uuid.uuid4().hex
        self.history = persistence.history
        self.channel = channel
        # Per chat session (the Gradio session hash, or "cli"): its history
        # session ID, and the customer verified in it. History is shown only
        # for a customer verified in the current session.
        self.history_sessions: dict[str, str] = {}
        self.customers: dict[str, int] = {}

    def _record(self, session_key: str, thread_id: str, role: str, content: str) -> None:
        """Save a message to the history. A history failure never breaks the chat."""
        try:
            if session_key not in self.history_sessions:
                self.history_sessions[session_key] = self.history.start_session(self.channel)
            self.history.record_message(
                self.history_sessions[session_key], thread_id, role, content
            )
        except Exception:
            logger.exception("Could not save a message to the history")

    def _link_customer(self, session_key: str, thread_id: str, customer_id: int) -> None:
        self.customers[session_key] = customer_id
        try:
            self.history.link_customer(self.history_sessions[session_key], thread_id, customer_id)
        except Exception:
            logger.exception("Could not link the conversation to the customer")

    @staticmethod
    def _text(content) -> str:
        """The plain text of a message, whether content is a string or a list of parts."""
        if isinstance(content, str):
            return content
        return "".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
            if isinstance(part, (str, dict))
        )


    def query(
        self, text: str, thread_id: str | None = None, session_key: str = CLI_SESSION
    ) -> str:
        """Send one message to the agent and return its answer.

        `thread_id` picks the conversation. It defaults to the terminal session's.
        """
        thread_id = thread_id or self.thread_id
        config = {"configurable": {"thread_id": thread_id}}
        self._record(session_key, thread_id, "customer", text)

        if thread_id in self.waiting:
            # The graph paused to ask something, so this message is the answer.
            self.waiting.discard(thread_id)
            result = self.agent.invoke(Command(resume=text), config)
        else:
            result = self.agent.invoke(
                {"messages": [HumanMessage(content=text)], "user_query": text},
                config,
            )

        customer_id = result.get("customer_id")
        if customer_id and session_key in self.history_sessions:
            self._link_customer(session_key, thread_id, customer_id)

        # The graph paused to ask the user something (human in the loop).
        pending = result.get("__interrupt__")
        if pending:
            self.waiting.add(thread_id)
            question = pending[0].value
            reply = question["question"] if isinstance(question, dict) else str(question)
            self._record(session_key, thread_id, "assistant", reply)
            return reply

        answer = result.get("final_answer", "")
        if not answer:
            return "Sorry, I wasn't able to process that. Could you try rephrasing?"
        self._record(session_key, thread_id, "assistant", answer)
        return answer

    def chat(self, message: str, history: list[dict], request: gr.Request = None) -> str:
        """The chat function for Gradio, bound to the compiled agent."""
        session = getattr(request, "session_hash", None) or "default"
        print("Session: ", session)
        # An empty history means a new conversation (first load or chat cleared).
        if not history or session not in self.threads:
            self.threads[session] = str(uuid7())
        thread_id = self.threads[session]

        # The graph's checkpointer keeps the conversation for this thread, so
        # only the new message is sent. Gradio's `history` is not replayed.
        try:
            return self.query(message, thread_id, session)
        except Exception as exc:  # show any failure in the chat instead of crashing
            return f"Sorry, something went wrong ({type(exc).__name__}): {exc}"

    def history_list(self, request: gr.Request):
        """Open the history panel and list the verified customer's conversations."""
        session = getattr(request, "session_hash", None) or "default"
        customer_id = self.customers.get(session)
        if customer_id is None:
            return gr.Sidebar(open=True), gr.Dropdown(choices=[], value=None), NEED_VERIFY_MESSAGE
        try:
            found = self.history.list_conversations(customer_id)
        except Exception:
            logger.exception("Could not load the history")
            return gr.Sidebar(open=True), gr.Dropdown(choices=[], value=None), "History is unavailable."
        choices = [(f"{c.title} · {c.last_active_at:%b %d, %H:%M}", c.id) for c in found]
        note = f"{len(found)} conversation(s)." if found else "No previous conversations yet."
        return gr.Sidebar(open=True), gr.Dropdown(choices=choices, value=None), note

    def history_show(self, conversation_id: str | None, request: gr.Request) -> list[dict]:
        """The messages of one past conversation, only if it is the verified customer's."""
        session = getattr(request, "session_hash", None) or "default"
        customer_id = self.customers.get(session)
        if not conversation_id or customer_id is None:
            return []
        try:
            messages = self.history.get_messages(conversation_id, customer_id)
        except Exception:
            logger.exception("Could not load the conversation")
            return []
        return [
            {"role": "user" if m.role == "customer" else "assistant", "content": m.content}
            for m in messages
        ]

    def build_ui(self) -> gr.Blocks:
        with gr.Blocks(title="Music store assistant") as demo:
            with gr.Row(equal_height=True):
                gr.Markdown("# Music store assistant")
                history_btn = gr.Button(
                    "🕘", elem_id="history-btn", scale=0, min_width=48, size="sm"
                )
            with gr.Sidebar(label="History", open=False, position="right", width=380) as sidebar:
                gr.Markdown("### Previous conversations")
                note = gr.Markdown(NEED_VERIFY_MESSAGE)
                picker = gr.Dropdown(label="Conversation", choices=[], interactive=True)
                viewer = gr.Chatbot(label="Read only", height=420)
            gr.ChatInterface(
                self.chat,
                description="Ask about artists, albums, songs and genres in our catalog.",
                examples=["What albums does Led Zeppelin have?", "Show me some jazz songs"],
            )
            history_btn.click(self.history_list, None, [sidebar, picker, note])
            picker.change(self.history_show, picker, viewer)
        return demo


    def loop(self):
        print("Digital Music Store Assistant (type 'quit' to exit) \n")
        while True:
            try:
                user_input = input("You:")
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in ("quit", "exit", "bye"):
                print("Goodbye!")
                break
            answer = self.query(user_input)
            print(f"\n Assistant: {answer}")

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Digital Music Store Assistant")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("-cli", action="store_true", help="chat in the terminal")
    mode.add_argument("-ui", action="store_true", help="launch the Gradio web UI")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    health = verify_database()
    if not health.ok:
        print(f"Database check failed: {health.error}", file=sys.stderr)
        return 1
    print(f"Database OK ({health.table_count} tables)")

    try:
        settings = load_settings()
    except ValueError as exc:
        print(f"Settings error: {exc}", file=sys.stderr)
        return 1

    try:
        with open_persistence(settings.database_url) as persistence:
            assistance = DigitalMusicAssistant(
                settings, persistence, channel="ui" if args.ui else "cli"
            )
            if args.ui:
                assistance.build_ui().launch(server_port=settings.port)
            else:
                assistance.loop()
    except Exception as exc:  # e.g. Postgres unreachable
        print(f"Persistence error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
