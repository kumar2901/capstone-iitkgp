import json
from pathlib import Path

class ChatHistory:
    """Manages conversation messages for the medical assistant."""

    def __init__(self):
        self.messages: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def get_messages(self) -> list[dict]:
        return self.messages[:]

    def format_for_display(self) -> str:
        lines = []
        for m in self.messages:
            if m["role"] == "user":
                lines.append(f"\n👤 You: {m['content']}")
            elif m["role"] == "assistant":
                lines.append(f"\n🤖 Assistant: {m['content']}")
        return "\n".join(lines)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.messages, indent=2, ensure_ascii=False))

    def __len__(self) -> int:
        return len(self.messages)
