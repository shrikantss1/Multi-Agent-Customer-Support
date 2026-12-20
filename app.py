"""Chat UI for the music catalog agent.

Run with `python app.py -cli` (terminal) or `python app.py -ui` (Gradio). The UI only sends messages to the agent built in
src/agents/graph.py. It never calls a tool itself. It needs an API key in .env.
"""

import argparse
import sys

import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from langchain_openai import ChatOpenAI
from langsmith import uuid7

from src.agents.graph import build_music_agent
from src.config import load_settings
from src.db.database import verify_database
from src.config import llm
import uuid

class DigitalMusicAssistant:
    """Chat assistant for the digital music store, with a Gradio UI and a terminal loop."""

    def __init__(self, settings):
        self.threads: dict[str, str] = {}
        # Threads whose run is paused, waiting for the user to answer a question.
        self.waiting: set[str] = set()

        self.agent = build_music_agent()
        self.thread_id = uuid.uuid4().hex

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


    def query(self, text: str, thread_id: str | None = None) -> str:
        """Send one message to the agent and return its answer.

        `thread_id` picks the conversation. It defaults to the terminal session's.
        """
        thread_id = thread_id or self.thread_id
        config = {"configurable": {"thread_id": thread_id}}

        if thread_id in self.waiting:
            # The graph paused to ask something, so this message is the answer.
            self.waiting.discard(thread_id)
            result = self.agent.invoke(Command(resume=text), config)
        else:
            result = self.agent.invoke(
                {"messages": [HumanMessage(content=text)], "user_query": text},
                config,
            )

        # The graph paused to ask the user something (human in the loop).
        pending = result.get("__interrupt__")
        if pending:
            self.waiting.add(thread_id)
            question = pending[0].value
            return question["question"] if isinstance(question, dict) else str(question)

        answer = result.get("final_answer", "")
        if not answer:
            answer = "Sorry, I wasn't able to process that. Could you try rephrasing?"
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
            return self.query(message, thread_id)
        except Exception as exc:  # show any failure in the chat instead of crashing
            return f"Sorry, something went wrong ({type(exc).__name__}): {exc}"

    def build_ui(self) -> gr.ChatInterface:
        return gr.ChatInterface(
            self.chat,
            title="Music store assistant",
            description="Ask about artists, albums, songs and genres in our catalog.",
            examples=["What albums does Led Zeppelin have?", "Show me some jazz songs"],
        )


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

    assistance = DigitalMusicAssistant(settings)
    if args.ui:
        assistance.build_ui().launch(server_port=settings.port)
    else:
        assistance.loop()
    return 0

if __name__ == "__main__":
    sys.exit(main())
