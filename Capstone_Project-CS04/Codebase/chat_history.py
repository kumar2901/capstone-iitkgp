"""Conversation memory: stores user/assistant turns, displays them and saves them to JSON."""
import json
from pathlib import Path

class ChatHistory:
    """Manages conversation messages for the medical assistant."""

    def __init__(self):
        """Start with an empty message list."""
        self.messages: list[dict] = []

    def add(self, role: str, content: str) -> None:
        """Append one message ('user' or 'assistant')."""
        self.messages.append({"role": role, "content": content})

    def pop_last(self) -> None:
        """Remove the most recent message (used to undo a question whose answer failed)."""
        if self.messages:
            self.messages.pop()

    def get_messages(self) -> list[dict]:
        """Return a copy of all messages in order."""
        return self.messages[:]

    def format_for_display(self) -> str:
        """Render the conversation as readable terminal text."""
        lines = []
        for m in self.messages:
            if m["role"] == "user":
                lines.append(f"\n👤 You: {m['content']}")
            elif m["role"] == "assistant":
                lines.append(f"\n🤖 Assistant: {m['content']}")
        return "\n".join(lines)

    def save(self, path: str, meta: dict | None = None) -> None:
        """Write the conversation (and optional session metadata: triage, tags, entities,
        per-turn evidence) to a JSON file; creates parent folders. Contains de-identified text only."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"session": meta or {}, "messages": self.messages}
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def __len__(self) -> int:
        """Number of stored messages."""
        return len(self.messages)
